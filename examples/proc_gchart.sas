/* PROC GCHART: legacy bar and pie charts rendered to PNG. */
data sales;
  input region $ amount;
  datalines;
East 100
West 150
East 200
West 120
East 80
;
run;

/* frequencies plus a sum-of-AMOUNT bar chart */
proc gchart data=sales out="examples/data/gchart_bars.png";
  vbar region;
  hbar region / sumvar=amount type=sum;
run;

/* pie of frequencies */
proc gchart data=sales out="examples/data/gchart_pie.png";
  pie region;
run;
