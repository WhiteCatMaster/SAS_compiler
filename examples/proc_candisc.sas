/* Focused PROC CANDISC: pooled-covariance LDA classification. */
data candisc_input;
  input x1 x2 group $;
  datalines;
1.0 2.0 A
2.0 1.0 A
1.5 1.5 A
2.5 2.5 A
.  2.0 A
20.0 21.0 B
21.0 20.0 B
20.5 20.5 B
19.5 20.0 B
21.5 21.5 B
10.0 20.0 C
11.0 21.0 C
10.0 21.0 C
11.0 20.0 C
10.5 20.5 C
;
run;

proc candisc data=work.candisc_input out=work.candisc_scored;
  class group;
  var x1 x2;
  priors equal;
run;

proc print data=work.candisc_scored;
  /* The scored data also contains _INTO_ and prob_A/prob_B/prob_C. */
  var x1 x2 group;
run;
