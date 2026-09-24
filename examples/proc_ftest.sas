/* PROC FTEST: one-sample variance and two-group variance-ratio tests. */
data ftest_values;
  input group $ value;
  datalines;
A 1
A 2
A 3
A 4
B 1
B 3
B 5
;
run;

/* Test the variance of the pooled values against H0=1. */
proc ftest data=ftest_values h0=1 alpha=.05;
  var value;
run;

/* Compare the first-observed group's variance with the second group's. */
proc ftest data=ftest_values h0=1 alpha=.05;
  class group;
  var value;
  output out=ftest_ratio;
run;

proc print data=ftest_ratio;
run;
