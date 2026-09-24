/* Focused PROC VAR metadata report. */
data people;
  input name $ age score;
  label name = "Person name"
        age  = "Age in years"
        score = "Score";
  format age comma8.1 score best8.2;
  datalines;
Alice 30 1.25
Bob   41 2.50
Carol 29 3.00
;
run;

/* Print a report and capture the same descriptor in WORK.PEOPLE_META. */
proc var data=people;
  output out=people_meta;
run;

/* Report-local overrides do not rewrite the source dataset attributes. */
proc var data=people noprint;
  label age = "Age (years)";
  output out=people_meta_updated;
run;

proc print data=people_meta_updated;
run;
