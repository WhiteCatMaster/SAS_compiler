/* PROC PRINTTO: route the listing (and optionally the log) to files. */
data sales;
  input region $ amount;
  datalines;
East 100
West 150
;
run;

/* listing goes to the file until PRINT=PRINT restores it */
proc printto print="examples/data/printto_listing.lst" new;
run;

proc print data=sales;
run;

proc printto print=print;
run;

/* this report shows on the normal listing again */
proc means data=sales;
  var amount;
run;
