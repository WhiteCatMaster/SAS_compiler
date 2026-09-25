/* PROC GLIMMIX: binary logistic data with one random intercept.
   The focused runtime uses statsmodels' BinomialBayesMixedGLM and scores
   fixed-effect fitted probabilities through OUTPUT OUT= P=. */
data work.glim_binary;
  input subject $ x1 x2 y;
  datalines;
1 0.5123 1.5500 1
1 -0.1654 1.5885 1
1 0.7728 -0.8863 1
1 -0.8902 0.1874 1
1 1.0093 -0.8455 1
2 0.1263 -1.4880 0
2 -1.2032 -1.2999 0
2 -0.7904 -1.1810 0
2 0.6813 0.3611 0
2 0.0992 -1.0571 1
3 -1.0186 -1.0805 0
3 0.3463 -0.9214 0
3 0.3118 0.8976 1
3 0.6564 -1.3951 0
3 1.4581 -1.3129 1
4 2.2271 -0.4140 1
4 -0.1426 -0.7970 1
4 -1.6379 -0.2214 0
4 0.1514 1.3545 1
4 -0.2180 0.3224 1
5 -0.0232 2.9569 0
5 -1.3122 0.6756 1
5 -0.2710 -0.6765 1
5 -1.5154 -0.9222 0
5 -0.2442 -0.7580 1
6 -0.1483 -0.6402 0
6 0.7293 -0.4514 1
6 0.9205 0.4656 0
6 0.5983 -1.5167 0
6 -0.0061 0.2185 1
7 0.3423 0.7313 1
7 -0.3283 0.4712 0
7 1.4653 0.3944 0
7 0.9863 -1.3859 1
7 -0.4546 0.2011 1
8 0.1767 0.6218 1
8 -0.4465 0.6522 0
8 0.2274 -0.1262 0
8 -0.1577 2.0514 0
8 -0.9753 -0.7720 0
9 0.1820 -0.3397 0
9 -0.5054 0.1466 0
9 -0.3396 0.8020 0
9 -0.5473 -0.3385 1
9 0.2778 0.8785 0
10 -0.0511 -1.3698 0
10 0.6166 -2.1121 1
10 0.6641 -1.2323 1
10 0.9154 1.2060 1
10 0.9543 0.3343 0
11 -0.2685 1.2191 0
11 1.3271 -1.4934 1
11 -0.7832 0.4830 0
11 -0.0135 0.8621 0
11 1.0996 0.3080 1
12 -0.7735 -2.1873 0
12 1.3283 0.0057 0
12 1.6389 0.3039 1
12 -1.5954 0.8902 0
12 0.8422 0.8867 0
;
run;

proc glimmix data=work.glim_binary;
  class subject;
  model y = x1 x2 / dist=binary link=logit;
  random intercept / subject=subject;
  output out=work.glim_binary_scores p=predicted_probability;
run;

proc print data=work.glim_binary_scores;
  id subject;
  var subject x1 x2 y predicted_probability;
run;
