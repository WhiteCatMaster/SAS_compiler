/* PROC SYSLIN: two-stage least squares for simultaneous equations. */
data market;
  input price quantity income rainfall;
  datalines;
10 100 50 20
12 90 52 18
9 110 48 22
11 95 51 19
13 85 53 17
8 120 47 24
12 92 52 18
10 102 50 21
;
run;

/* supply shifts with rainfall (instrument); demand shifts with income */
proc syslin data=market;
  endogenous price quantity;
  instruments income rainfall;
  model quantity = price income;
  model quantity = price rainfall;
  output out=sysout p=;
run;

proc print data=sysout;
run;
