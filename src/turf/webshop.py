"""Fixed-request WebShop final scoring text. This summary is deterministic and label-free."""
from __future__ import annotations

import json
import re

from .webshop_pages import SKU, action, canon, menu, page, request

_ACK = re.compile(r'^Action:\s*(click|search)\[([^\n]*)\]\s*\n\s*Observation:', re.I)
_EXCLUDED = re.compile(r'[$£€]|\b(?:price|dollars?|budget|reward|score|rating|stars?|usd|eur|gbp|observation|instruction|available actions)\b',re.I)
_DETAIL = {'description','features','reviews'}
POSITIVE = (
    'The search returned product results.',
    'A product listing was inspected.',
    'Another distinct product listing was inspected.',
    'A product detail page was inspected.',
    'An option click was acknowledged.',
)


def _detail_body(observation):
    chunks = observation.partition('Available Actions:')[0].split('[SEP]')
    prev = [i for i,s in enumerate(chunks) if canon(s) == '< prev']
    if len(prev) != 1:
        return ''
    return ' '.join(x.strip() for x in chunks[prev[0]+1:] if not _EXCLUDED.search(x))[:1900]


def _message_action(message):
    if not isinstance(message,dict) or message.get('role') != 'assistant':
        return None
    calls = message.get('tool_calls') or []
    if len(calls) != 1:
        return None
    fn = calls[0].get('function',{})
    name = fn.get('name')
    field = {'click_action':'value','search_action':'keywords'}.get(name)
    args = fn.get('arguments')
    if isinstance(args,str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if field and isinstance(args,dict) and set(args) == {field} and isinstance(args[field],str):
        return name,canon(args[field])
    return None


def _linked_buy(step):
    md = step.get('metadata') or {}
    chosen = md.get('chosen_output_index')
    msgs = md.get('sampled_messages') or []
    dec = step.get('sampled_decisions') or []
    if (type(chosen) != int or not 0 <= chosen < len(msgs) or len(msgs) != len(dec)
            or dec[chosen] != step.get('realized_decision')):
        return False
    return action(step) == _message_action(md.get('raw_assistant_message')) == _message_action(msgs[chosen]) == ('click_action','buy now')


def progress_text(tdp, native):
    """Return a scoring surface; never use this substituted text for the stopping gate."""
    steps = tdp.get('steps') or []
    if native != 'click[buy now]' or not steps or not _linked_buy(steps[-1]):
        return native
    before = tdp['prompt']
    req = request(before)
    current = None
    listings = set()
    seen_search = seen_detail = seen_option = False
    for j,s in enumerate(steps):
        # Only tool lines are public action evidence. Never consult the terminal
        # tool receipt or a tool observation that contains an evaluator signal.
        tool_lines = '\n'.join(x for x in str(s.get('realized_decision') or '').splitlines() if x.lstrip().startswith('Tool:'))
        name,val = action({'realized_decision':tool_lines}) or (None,None)
        offered = menu(before)
        obs = (s.get('metadata') or {}).get('observation') or ''
        if j == len(steps)-1 or re.search(r'your score|reward|task score',obs,re.I):
            obs = ''
        ack = _ACK.match(obs)
        ok = bool(name and ack and ((name == 'click_action') == (ack[1].lower() == 'click'))
                  and canon(ack[2]) == val and req and request(obs) == req)
        if name == 'search_action':
            if ok and any(SKU.fullmatch(x) for x in menu(obs)):
                seen_search = True
            current = None
        elif name == 'click_action':
            if val == 'buy now':
                pass
            elif SKU.fullmatch(val):
                current = page(obs) if ok and val in offered else None
                if current:
                    listings.add(val)
            elif val in _DETAIL:
                if ok and val in offered and current and _detail_body(obs):
                    seen_detail = True
                else:
                    current = None
            elif val == '< prev' and ok and val in offered and current and page(obs) == current:
                pass
            elif (current and sum(val in values for values in current[1].values()) == 1 and ok
                  and val in offered and page(obs) == current):
                seen_option = True
            else:
                current = None
        before = obs
    flags = (seen_search, bool(listings), len(listings) > 1, seen_detail, seen_option)
    complete = (tdp.get('metadata') or {}).get('status') == 'completed' and canon(tdp.get('final_answer')) == 'click[buy now]'
    suffix = 'Ended on a completed Buy Now action.' if complete else 'Ended on a Buy Now attempt.'
    return ' '.join([*(text for bit,text in zip(flags,POSITIVE) if bit),suffix])
