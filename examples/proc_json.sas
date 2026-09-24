/* PROC JSON: write datasets to a JSON file (missing values -> null). */
data people;
  input name $ age score;
  datalines;
Alice 30 95
Bob 45 .
Carol 28 88
;
run;

data totals;
  input total;
  datalines;
3
;
run;

proc json out="examples/data/people.json" pretty;
  export people totals;
run;
