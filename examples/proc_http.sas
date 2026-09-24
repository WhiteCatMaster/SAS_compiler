/* PROC HTTP: fetch a URL body into a file (file:// works offline). */
proc http url="file://examples/data/people.csv" out="examples/data/http_copy.csv";
run;
