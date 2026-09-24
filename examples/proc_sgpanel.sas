/* PROC SGPANEL: the same plots faceted by PANELBY levels. */
data students;
  input hours score region $;
  datalines;
1 60 East
2 65 East
3 70 West
4 75 West
5 80 East
6 85 West
7 90 East
8 95 West
;
run;

/* one scatter cell per region, shared axes */
proc sgpanel data=students out="examples/data/sgpanel_scatter.png";
  panelby region;
  scatter x=hours y=score;
run;

/* two regions side by side with a fixed grid */
proc sgpanel data=students out="examples/data/sgpanel_vbar.png";
  panelby region / rows=1 columns=2;
  vbar region;
run;
