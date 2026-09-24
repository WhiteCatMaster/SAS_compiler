/* Focused PROC GEE example: repeated numeric measurements with an
   exchangeable working correlation and empirical (sandwich) inference. */
data work.clinic_visits;
  input subject visit baseline score;
  datalines;
1 1 10 29.0
1 2 11 30.1
1 3 12 30.8
1 4 13 31.4
2 1 14 32.2
2 2 15 33.0
2 3 16 33.7
2 4 17 34.1
3 1  8 26.5
3 2  9 27.1
3 3 10 28.0
3 4 11 28.4
4 1 18 35.0
4 2 19 35.6
4 3 20 36.3
4 4 21 36.9
5 1 12 29.7
5 2 13 30.2
5 3 14 31.1
5 4 15 31.8
6 1 16 32.8
6 2 17 33.5
6 3 18 34.0
6 4 19 34.6
7 1  6 25.2
7 2  7 25.8
7 3  8 26.3
7 4  9 27.0
8 1 20 37.1
8 2 21 37.8
8 3 22 38.2
8 4 23 38.9
9 1  9 27.4
9 2 10 28.0
9 3 11 28.6
9 4 12 29.2
10 1 15 32.0
10 2 16 32.6
10 3 17 33.3
10 4 18 33.9
;
run;

proc gee data=work.clinic_visits;
  class subject;
  model score = baseline / dist=normal link=identity;
  repeated subject=subject / type=exch;
  /* OUTPUT is this compiler's documented fitted/residual extension. */
  output out=work.gee_scores p=predicted_score residual=score_residual;
run;

proc print data=work.gee_scores;
  id subject;
  var subject visit baseline score predicted_score score_residual;
run;
