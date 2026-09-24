/* PROC SEVERITY: fit candidate loss distributions, compare by AIC. */
data claims;
  input loss;
  datalines;
1200
2500
800
5000
3100
1500
4200
900
2700
1900
;
run;

proc severity data=claims outest=sevfit;
  loss loss;
  dist lognormal gamma weibull exponential;
run;

proc print data=sevfit;
run;
