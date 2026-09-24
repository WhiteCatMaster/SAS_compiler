/* PROC VARMAX: vector autoregression for related time series. */
data rates;
  input r1 r2;
  datalines;
1.20 0.80
1.30 0.90
1.10 0.70
1.40 1.00
1.25 0.85
1.35 0.95
1.15 0.75
1.45 1.05
1.30 0.88
1.38 0.92
1.22 0.81
1.41 0.99
1.28 0.86
1.33 0.91
1.19 0.79
1.44 1.02
1.31 0.89
1.36 0.93
1.24 0.83
1.42 0.97
;
run;

/* VAR(1) with fitted values and residuals */
proc varmax data=rates;
  model r1 r2 / p=1;
  output out=varout p= r=;
run;

proc print data=varout(obs=5);
run;
