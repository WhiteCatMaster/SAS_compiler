/* PROC SGSCATTER: scatter matrices and comparative scatter panels. */
data cars;
  input mpg weight horsepower;
  datalines;
25 3000 150
30 2500 110
20 3500 200
28 2700 130
22 3200 180
;
run;

/* all-pairs scatter matrix with histograms on the diagonal */
proc sgscatter data=cars out="examples/data/sgscatter_matrix.png";
  matrix mpg weight horsepower;
run;

/* explicit pairs plus a y-against-each-x comparison row */
proc sgscatter data=cars out="examples/data/sgscatter_compare.png";
  plot mpg*weight;
  compare mpg=(weight horsepower);
run;
