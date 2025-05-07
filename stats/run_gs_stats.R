#!/usr/bin/env Rscript
###################################################################
required_packages <- c("easystats", "e1071", "rstatix", "rcompanion", "lme4", "buildmer", "emmeans", "car","tidyverse","readr","argparse","broom.mixed","flexplot")
# install missing packages
install_if_missing <- required_packages[!(required_packages %in% installed.packages()[, "Package"])]
if (length(install_if_missing)) install.packages(install_if_missing)

# load
lapply(required_packages, library, character.only = TRUE)

source('./rutils/stats_helper.R')

options(max.print=300)

###################################################################

bids.dir <- '/data/project/mb_monash/bids/derivatives/archive/analysis/with_subcortical/global_signal/'

###################################################################

# create a parser that will accept all the parameters of analysis
parser <- ArgumentParser()

parser$add_argument("--parcel", metavar = "parcel",
    type = "integer", nargs = "+", help = "Which parcellation to use")
parser$add_argument("--gs", metavar = "gs", type = "character",
    nargs = "+", help = "Whether to use data where global signal are regressed")
parser$add_argument("--fit", metavar = "fit", type = "character",
    nargs = "+", help = "Whether to use data where experimental events are regressed")
parser$add_argument("--lag", metavar = "lag", type = "integer",
    nargs = "+", help = "Which lag to analyze")

args <- parser$parse_args()

parcel <- args$parcel
gs <- fix_parser(args$gs)
fit <- fix_parser(args$fit)
lag <- args$lag

###################################################################

# begin analyzing item ~ state 

# time of onset to monitor when analysis begins
current_time <- format(Sys.time(), "%Y-%m-%dT%H:%M:%S")
print(sprintf("[%s] Starting on lag %s, fit=%s, gs=%s, parcel=%s across all ROI",
    current_time, lag, fit, gs, parcel))
flush.console()

mental.pattern <- sprintf('sub-.*_run-.*_amp-per-mental_parcel-%s_gs-%s_fit-events-%s',parcel,gs,fit)
mental.files <- list.files(path = bids.dir, pattern = mental.pattern, recursive = TRUE, full.names = TRUE)
mental.df <- lapply(mental.files, read.csv) %>% do.call(rbind, .)


alert.pattern <- sprintf('sub-.*_run-.*_amp-per-alert_parcel-%s_gs-%s_fit-events-%s',parcel,gs,fit)
alert.files <- list.files(path = bids.dir, pattern = alert.pattern, recursive = TRUE, full.names = TRUE)
alert.df <- lapply(alert.files, read.csv) %>% do.call(rbind, .)

mental.df$report <- ifelse(mental.df$report == 'NORECALL','MINDBLANK', mental.df$report)

mental.df <- extend_events(mental.df, how_many = 6, lag = lag, extend = 0)
alert.df <- extend_events(alert.df, how_many = 6, lag = lag, extend = 0)

alert.df |>
    mutate(mental_state = mental.df$state,
           alert_state = state,
           mental_state = factor(mental_state, levels=c("ONTASK","MINDWANDER","MINDBLANK")),
           alert_state = factor(alert_state, levels=c("ExSleepy","Sleepy","Alert","ExAlert")),
           alert_state = recode(alert_state, 'ExSleepy' = 'Sleepy', 'ExAlert' = 'Alert'),
           subj_ID = as.factor(subj_ID),
           run_ID = as.factor(run_ID)
    ) |>
    select(subj_ID,run_ID,mental_state,alert_state,global_signal_amplitude) |>
    filter(mental_state != '-1' & alert_state != '-1')-> gs.df 


full.model <- glmer(global_signal_amplitude ~ mental_state * alert_state + (1|subj_ID), 
              data= gs.df, 
              family = Gamma(link='log'),              
              control = glmerControl(optimizer ='optimx', optCtrl=list(method='nlminb')))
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

res <- rbind(main.mental,main.alert,int.mental,int.alert)

# create file to save data
res.name <- sprintf("results_amp_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv", parcel, gs, fit, lag)
data.name <- sprintf("dataframe_amp_parcel-%s_gs-%s_fit-events-%s_lag-%s.csv", parcel, gs, fit, lag)

out.path <- file.path(bids.dir, 
                      sprintf("parcel_%s",parcel), 
                      sprintf("gs_%s", gs), 
                      sprintf("fit_events_%s",fit), 
                      "results")

if (!dir.exists(out.path)) {
    dir.create(out.path, recursive = TRUE)
}
# save data
write.csv(res, file.path(out.path, res.name))
write.csv(gs.df, file.path(out.path, data.name))