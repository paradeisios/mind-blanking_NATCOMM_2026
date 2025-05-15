#!/usr/bin/env Rscript
###################################################################
required_packages <- c("easystats", "e1071", "rstatix", "rcompanion", "lme4", "buildmer", "emmeans", "car","tidyverse","readr","argparse","broom.mixed","flexplot")
install_if_missing <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(install_if_missing)) install.packages(install_if_missing)

lapply(required_packages, library, character.only = TRUE)

source('./rutils/stats_helper.R')

options(max.print=300)

emm_options(pbkrtest.limit = 9000)


###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel", type = "integer", nargs = "+",
    help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character", nargs = "+",
    help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character", nargs = "+",
    help = "Whether to use data where experimental events are regressed")
parser$add_argument("--lag", metavar = "lag", type = "integer", nargs = "+",
    help = "Which lag to analyze")
parser$add_argument("--metric", metavar = "metric", type = "character",
    nargs = "+", help = "Which metric to analyze")
parser$add_argument("--cluster", metavar = "cluster", type = "integer",
    nargs = "+", help = "Which cluster to analyze")

args <- parser$parse_args()

parcel <- args$parcel
gs <- fix_parser(args$gs)
fit <- fix_parser(args$fit)
lag <- args$lag
metric <- args$metric
cluster <- args$cluster

###################################################################

# time of onset to monitor when analysis begins
current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting metric=%s, cluster=%s lag=%s, fit=%s, gs=%s, parcel=%s across all ROI",
    current_time,  metric, cluster, lag, fit, gs, parcel))
flush.console()

###################################################################

bids.dir <- '/data/project/mb_monash/bids/derivatives/archive/analysis/with_subcortical/'
distance.dir <- file.path(bids.dir,'distances')

pattern <- sprintf("distances2_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s.tsv.gz", metric, cluster, parcel, gs, fit)
files <- list.files(path = distance.dir, pattern = pattern, recursive = TRUE, full.names = TRUE)
    
df <- read.csv(files, sep = "\t") |>
  mutate(
    alert = sapply(strsplit(alert, "_"), `[`, 1),
    mental = sapply(strsplit(mental, "_"), `[`, 1),
    mental = ifelse(mental == "NORECALL", "MINDBLANK", mental)
  )

mental.df <- df |>
  mutate(report=mental) 
mental.df <- extend_events(mental.df, how_many = 6, lag = lag, extend = 0)

alert.df <- df |>
  mutate(report=alert) 
alert.df <- extend_events(alert.df, how_many = 6, lag = lag, extend = 0)


mental.df |>
  mutate(mental_state = state,
          alert_state = alert.df$state,
          mental_state = factor(mental_state, levels=c("ONTASK","MINDWANDER","MINDBLANK")),
          alert_state = factor(alert_state, levels=c("ExSleepy","Sleepy","Alert","ExAlert")),
          subj_ID = as.factor(subj_ID),
          run_ID = as.factor(run_ID),
          alert_state = recode(alert_state, 'ExSleepy' = 'Sleepy', 'ExAlert' = 'Alert')
        ) |>
  filter(mental_state != '-1' & alert_state != '-1')-> distance.df 

distance.path <- file.path(distance.dir,"dataframes")

if (!dir.exists(distance.path)) {
  dir.create(distance.path, recursive = TRUE)
}

write.csv(distance.df, file.path(distance.path, sprintf("distances2_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv", metric, cluster, parcel, gs, fit,lag)))


res.path <- file.path(distance.dir,"results")

if (!dir.exists(res.path)) {
  dir.create(res.path, recursive = TRUE)
}

all.models <- list()

for (c in seq(cluster)){

    print(c)

    formula <- sprintf('P%s ~ mental_state * alert_state + (1|subj_ID)', c) #create the formula

    full.model <- lmer(formula = formula,data = distance.df) # fit model

    mental_contrasts <- emmeans(full.model, pairwise ~ mental_state, adjust = "fdr")$contrasts
    summary(mental_contrasts, infer = c(TRUE, TRUE)) -> main.mental

    alert_contrasts <- emmeans(full.model, pairwise ~ alert_state, adjust = "fdr")$contrasts
    summary(alert_contrasts, infer = c(TRUE, TRUE)) -> main.alert

    int1_contrasts <- emmeans(full.model, pairwise ~ mental_state|alert_state, adjust = "fdr")$contrasts
    summary(int1_contrasts, infer = c(TRUE, TRUE))|>
        mutate(contrast = paste(alert_state,contrast,sep=":"))|>
        select(-alert_state) -> int.mental

    int2_contrasts <- emmeans(full.model, pairwise ~ alert_state|mental_state, adjust = "fdr")$contrasts
    summary(int2_contrasts, infer = c(TRUE, TRUE))|>
        mutate(contrast = paste(mental_state,contrast,sep=":"))|>
        select(-mental_state) -> int.alert

    df.model <- rbind(main.mental,main.alert,int.mental,int.alert)
    df.model$pattern <- sprintf("P%s",c)
    df.model
    
    all.models[[c]] <- df.model
}

# Stack all into one data frame
final.results <- do.call(rbind, all.models)

write.csv(final.results, file.path(res.path, sprintf("results_metric-%s_cluster-%s_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv", metric, cluster, parcel, gs, fit,lag)))
