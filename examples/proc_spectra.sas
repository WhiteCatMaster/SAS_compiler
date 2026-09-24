/* PROC SPECTRA: deterministic, unwindowed periodogram of two series. */
data signal;
  input t y1 y2;
  datalines;
0  0  1
1  1  0
2  0 -1
3 -1  0
4  0  1
5  1  0
6  0 -1
7 -1  0
;
run;

proc spectra data=signal out=spectrum p coef adjmean;
  var y1 y2;
run;

proc print data=spectrum(obs=5);
run;
