proc trantab;
  translate swapcase ('abc') to ('ABC');
run;

data translated;
  source = 'abc';
  result = translate(source, 'swapcase');
run;

proc print data=translated;
run;
