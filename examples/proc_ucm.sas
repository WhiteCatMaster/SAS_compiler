/* PROC UCM: unobserved-components model for a trending series. */
data sales;
  input t revenue;
  datalines;
1 101
2 104
3 106
4 109
5 112
6 114
7 117
8 120
9 122
10 125
11 127
12 130
;
run;

/* stochastic level + slope with a 4-step forecast */
proc ucm data=sales;
  model revenue;
  level;
  slope;
  forecast lead=4 outfor=fc;
run;

proc print data=fc;
run;
