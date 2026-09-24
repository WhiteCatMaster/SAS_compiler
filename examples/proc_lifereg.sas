/* Focused right-censored Weibull AFT regression. */
data survival;
  input time x status;
  datalines;
1.2  -1.0  0
1.8  -0.8  0
2.1  -0.6  0
2.7  -0.4  0
3.4  -0.2  0
4.0   0.0  1
4.8   0.2  0
5.5   0.4  0
6.4   0.6  0
7.2   0.8  1
8.0   1.0  0
9.1   1.2  0
10.5  1.4  0
12.0  1.6  1
13.7  1.8  0
15.6  2.0  0
;
run;

proc lifereg data=survival distribution=weibull;
  model time*status(1) = x;
  output out=survival_scores predicted=median_lifetime cdf=event_cdf;
run;

proc print data=survival_scores;
  var time x status median_lifetime event_cdf;
run;
