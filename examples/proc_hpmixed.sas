/* PROC HPMIXED: one numeric response, plain numeric fixed effects, and one
   random intercept.  Complete rows are scored in input order. */
data work.hpmixed_demo;
  input subject $ age income score;
  datalines;
S01 42 52 54.500
S01 43 55 56.050
S01 44 51 55.850
S01 45 58 58.400
S01 46 60 59.700
S02 39 48 51.800
S02 40 50 53.100
S02 41 53 54.650
S02 42 49 54.450
S02 43 57 57.250
S03 47 62 62.400
S03 48 65 63.950
S03 49 61 63.750
S03 50 66 65.800
S03 51 64 66.100
S04 35 45 49.250
S04 36 47 50.550
S04 37 44 50.600
S04 38 50 52.900
S04 39 49 53.450
S05 52 70 69.800
S05 53 72 71.100
S05 54 68 70.900
S05 55 75 73.450
S05 56 73 73.750
S06 31 40 46.200
S06 32 42 47.500
S06 33 41 48.050
S06 34 45 49.850
S06 35 44 50.400
S07 45 59 62.850
S07 46 61 64.150
S07 47 60 64.700
S07 48 63 66.250
S07 49 65 67.550
S08 38 51 55.950
S08 39 54 57.500
S08 40 52 57.800
S08 41 56 59.600
S08 42 55 60.150
S09 50 67 70.250
S09 51 69 71.550
S09 52 71 72.850
S09 53 70 73.400
S09 54 74 75.200
S10 33 43 51.350
S10 34 46 52.900
S10 35 45 53.450
S10 36 48 55.000
S10 37 47 55.550
;
run;

proc hpmixed data=work.hpmixed_demo method=reml;
  class subject;
  model score = age income;
  random intercept / subject=subject;
  output out=work.hpmixed_scored
         predicted=predicted
         residual=residual
         blup=subject_blup;
run;

proc print data=work.hpmixed_scored;
  var subject age income score predicted residual subject_blup;
run;
