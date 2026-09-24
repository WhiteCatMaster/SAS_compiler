/* PROC GPLOT: legacy PLOT y*x overlays rendered to PNG. */
data students;
  input hours score;
  datalines;
1 60
2 65
3 70
4 75
5 80
6 85
7 90
8 95
;
run;

/* plain scatter overlay */
proc gplot data=students out="examples/data/gplot_scatter.png";
  plot score*hours;
run;

/* joined line with star markers via SYMBOL */
proc gplot data=students out="examples/data/gplot_line.png";
  plot score*hours;
  symbol1 i=join v=star;
run;
