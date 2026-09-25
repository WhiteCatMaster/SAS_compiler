data points;
  input xvar yvar;
  datalines;
0.5 0.5
2.0 2.0
0.2 0.2
;
run;

data polygons;
  input poly_id x y;
  datalines;
1 0 0
1 1 0
1 1 1
1 0 1
;
run;

proc ginside data=points map=polygons out=inout;
  id poly_id;
  x xvar;
  y yvar;
run;

proc print data=inout;
run;
