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


# Define the custom summary function with rounding
describe_variable <- function(x) {

  desc <- data.frame(
    Mean = round(mean(x, na.rm = TRUE), 3),
    Median = round(median(x, na.rm = TRUE), 3),
    Min = round(min(x, na.rm = TRUE), 3),
    Max = round(max(x, na.rm = TRUE), 3),
    Variance = round(var(x, na.rm = TRUE), 3),
    SD = round(sd(x, na.rm = TRUE), 3),
    IQR1 = round(quantile(x, 0.25, na.rm = TRUE), 3),
    IQR3 = round(quantile(x, 0.75, na.rm = TRUE), 3),
    Skewness = round(skewness(x, na.rm = TRUE), 3),
    Kurtosis = round(kurtosis(x, na.rm = TRUE), 3)
  )

  return(desc)
}