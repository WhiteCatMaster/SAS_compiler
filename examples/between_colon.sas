/* BETWEEN and colon prefix operator demo */
data numbers;
  input x y name $;
  datalines;
5 10 Alice
12 8 Bob
3 20 Carol
15 15 Dave
;
run;

/* Numeric BETWEEN: flag values inside ranges */
data flagged;
  set numbers;
  in_range = x between 1 and 10;
  out_of_range = x not between 1 and 10;
  /* The NOT prefix form is equivalent */
  also_out = not x between 1 and 10;
  /* BETWEEN with expressions on bounds */
  mid = y between x-2 and x+2;
run;

proc print data=flagged;
run;

/* Character colon prefix: =: tests prefix (truncated comparison) */
data names;
  set numbers;
  starts_with_A = name =: "A";
  starts_with_Al = name =: "Al";
  eq_colon = name eq: "Al";
  lt_colon = name <: "B";
run;

proc print data=names;
run;

/* Combined: BETWEEN joined with other booleans */
data filtered;
  set numbers;
  if x between 1 and 10 and y between 5 and 15 then flag = 1;
  else flag = 0;
run;

proc print data=filtered;
run;
