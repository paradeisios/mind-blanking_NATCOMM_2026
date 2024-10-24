extend_events <- function(df, how_many = 6, lag = 0, extend = 0) {
  
  # get where you have a probe
  probe_indx <- which(df$report != "-1")

  # storage
  extended_array <- rep("-1", nrow(df))
  time_array <- rep("-1", nrow(df))
  
  # Iterate over the filtered rows
  for (indx in probe_indx) {
    
    start <- indx - how_many + lag
    end <- indx + lag + extend - 1
    
    extended_array[start:end] <- df$report[indx]
    time_array[start:end] <- seq(-how_many + 1, extend, by = 1)
  }
  
  df$state <- extended_array
  df$time <- time_array

  return (df)
}


fix_parser <- function(x){
  if (x == 'yes'){
    return ('True')
  } else{
    return('False')
  }
}