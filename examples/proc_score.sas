/* PROC SCORE: apply a small OUTSTAT-style coefficient table. */
data students;
  input id math english;
  datalines;
101 80 70
102 60 90
103 90 85
;
run;

data score_coefficients;
  length _type_ $8 _name_ $12;
  input _type_ $ _name_ $ math english;
  datalines;
MEAN . 76.666667 81.666667
STD . 15.275252 10.408333
SCORE composite 0.60 0.40
;
run;

proc score data=students score=score_coefficients out=student_scores;
  id id;
  var math english;
run;

proc print data=student_scores;
  id id;
  var composite;
run;
