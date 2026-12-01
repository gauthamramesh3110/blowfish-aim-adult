"""Age-range evaluation from completed fitted-model histograms; no private fitting."""
import numpy as np

STRATA = (('1-2',1,2),('3-5',3,5),('6-10',6,10),('11-20',11,20),('>20',21,10**9))


def range_metrics(actual, estimated, age_bins):
    actual, estimated = np.asarray(actual,dtype=float), np.asarray(estimated,dtype=float)
    assert actual.ndim==estimated.ndim==1 and actual.shape==estimated.shape
    k=len(actual)
    assert k==len(age_bins)
    true_cumulative=np.r_[0.,np.cumsum(actual)]
    fitted_cumulative=np.r_[0.,np.cumsum(estimated)]
    lo,hi=np.triu_indices(k+1,k=1)
    actual_ranges=true_cumulative[hi]-true_cumulative[lo]
    fitted_ranges=fitted_cumulative[hi]-fitted_cumulative[lo]
    errors=np.abs(fitted_ranges-actual_ranges)
    widths=hi-lo
    rows=[dict(lo_index=int(a),hi_index_exclusive=int(b),width_bins=int(w),
               lo_age=age_bins[a]['lo'],hi_age=age_bins[b-1]['hi'],
               true=float(x),estimated=float(y),absolute_error=float(e))
          for a,b,w,x,y,e in zip(lo,hi,widths,actual_ranges,fitted_ranges,errors)]
    return dict(age_range_mae_records=float(errors.mean()),
                age_range_mae_normalized=float(errors.mean()/actual.sum()),
                age_range_multi_bin_mae_records=float(errors[widths>=2].mean()),
                age_range_by_width={name:float(errors[(widths>=a)&(widths<=b)].mean())
                                    for name,a,b in STRATA if ((widths>=a)&(widths<=b)).any()},
                age_range_queries=rows)
