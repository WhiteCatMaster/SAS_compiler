/* PROC PLOT: old-school character (line-printer) scatter plots. */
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

proc plot data=students;
  plot score*hours;
  plot score*hours='o' hours*score;
run;
