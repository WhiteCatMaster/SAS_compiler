/* PROC NESTED: variance components for a nested (hierarchical) design. */
data yields;
  input farm plot yield;
  datalines;
1 1 20
1 1 22
1 2 25
1 2 27
2 1 30
2 1 32
2 2 35
2 2 37
;
run;

/* plots are nested within farms */
proc nested data=yields;
  class farm plot;
  var yield;
run;
