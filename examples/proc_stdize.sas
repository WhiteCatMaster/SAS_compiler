/* PROC STDIZE: location/scale standardization with several methods. */
data scores;
  input student $ math reading;
  datalines;
Ann 60 70
Bob 80 75
Cat 70 90
Dan 90 85
;
run;

/* z-scores into a new dataset */
proc stdize data=scores out=zs method=std;
  var math reading;
run;

/* center-only transform, in place */
proc stdize data=scores method=mean;
  var math;
run;

/* 0..1 range scaling */
proc stdize data=scores out=ranged method=range;
  var reading;
run;

proc print data=zs;
run;
