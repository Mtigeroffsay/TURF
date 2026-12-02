// Paired weighted AUROC and non-interpolated average precision.
// Input rows are sorted by decreasing risk. A group ends at the last tied score.
#include <cstdint>
#include <limits>
extern "C" void bootstrap_metric(int rows,int cols,int nkept,const uint16_t *weight,
    const int32_t *index,const uint8_t *positive,const uint8_t *end,double *out) {
  for (int i=0;i<rows;i++) {
    const auto *w=weight+(int64_t)i*cols; int p=0,n=0,tp=0,tn=0; double twice_auc=0,ap=0;
    for (int k=0;k<nkept;k++) {
      if (positive[k]) tp+=w[index[k]]; else tn+=w[index[k]];
      if (end[k]) {
        p+=tp; n+=tn;
        twice_auc+=tn*(2*p-tp);
        if (tp) ap+=(double)tp*p/(p+n);
        tp=tn=0;
      }
    }
    out[i*2]=(p&&n)? twice_auc/(2.0*p*n):std::numeric_limits<double>::quiet_NaN();
    out[i*2+1]=(p&&n)? ap/p:std::numeric_limits<double>::quiet_NaN();
  }
}
