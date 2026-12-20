# eICU-CRD PostgreSQL connection settings
# The password is read from the environment variable PGPASSWORD

library(RPostgreSQL)

# Open a connection
create_eicu_connection <- function() {
  drv <- dbDriver("PostgreSQL")
  con <- dbConnect(drv,
                   host = "localhost",
                   port = 5432,
                   dbname = "eICU",
                   user = "postgres",
                   password = Sys.getenv("PGPASSWORD"))
  return(con)
}

# Close a connection
close_eicu_connection <- function(con) {
  dbDisconnect(con)
}

# Run a query and return NULL on error
query_eicu <- function(con, query) {
  tryCatch({
    result <- dbGetQuery(con, query)
    return(result)
  }, error = function(e) {
    message("Query error: ", e$message)
    return(NULL)
  })
}
