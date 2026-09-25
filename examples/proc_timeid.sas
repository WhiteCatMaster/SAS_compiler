data dates;
  input date;
  datalines;
18262
18263
18265
18266
;
run;

proc timeid data=dates;
  id date interval=day;
run;
