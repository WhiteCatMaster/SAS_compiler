data candidates;
  input x1 x2;
  datalines;
-1 -1
-1 1
1 -1
1 1
0 0
2 0
0 2
-2 0
;
run;

proc optex data=candidates seed=1;
  model x1 x2;
  generate n=4 out=design;
run;

proc print data=design;
run;
