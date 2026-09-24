/* PROC COPY: duplicate WORK datasets into another WORK-style library. */
data sales;
  input region $ amount;
  datalines;
East 100
West 150
East 200
;
run;

data customers;
  input id age;
  datalines;
1 30
2 45
;
run;

/* copy one member by name */
proc copy in=work out=backup;
  select sales;
run;

/* everything except CUSTOMERS lands in ARCHIVE */
proc copy in=work out=archive;
  exclude customers;
run;

proc print data=backup_sales;
run;
