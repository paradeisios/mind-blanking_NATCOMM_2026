#!/usr/bin/env Rscript
###################################################################
suppressMessages(library(tidyverse))
suppressMessages(library(argparse))
suppressMessages(library(emmeans))
suppressMessages(library(car))
suppressMessages(library(lme4))

source("./rutils/stats_helper.R")

###################################################################

bids.dir <- "/data/project/mb_monash/bids/derivatives/analysis/with_subcortical/global_signal/"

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

# load data
mental.pattern <- sprintf('sub-.*_run-.*_amp-per-mental_parcel-%s_gs-%s_fit-events-%s',parcel,gs,fit)
mental.files <- list.files(path = bids.dir, pattern = mental.pattern, recursive = TRUE, full.names = TRUE)
mental.df <- lapply(mental.files, read.csv) %>% do.call(rbind, .)


alert.pattern <- sprintf('sub-.*_run-.*_amp-per-alert_parcel-%s_gs-%s_fit-events-%s',parcel,gs,fit)
alert.files <- list.files(path = bids.dir, pattern = alert.pattern, recursive = TRUE, full.names = TRUE)
alert.df <- lapply(alert.files, read.csv) %>% do.call(rbind, .)

mental.df$report <- ifelse(mental.df$report == 'NORECALL','MINDBLANK', mental.df$report)

### create a joint dataframe
mental.df <- extend_events(mental.df, how_many = 6, lag = lag, extend = 0)
alert.df <- extend_events(alert.df, how_many = 6, lag = lag, extend = 0)

alert.df %>% 
    mutate(mental.state = mental.df$state,
           alert.state = state
           )%>%
    select(subj_ID,run_ID,mental.state,alert.state,global_signal_amplitude) %>% 
    filter(!(subj_ID == 'sub-208' & run_ID == 2)) %>%
    mutate(run_ID = if_else(subj_ID == 'sub-207' & run_ID == 22, 4, run_ID),
           subj_ID = as.factor(subj_ID),
           run_ID = as.factor(run_ID)) %>%
    filter(mental.state != '-1' & alert.state != '-1')-> gs.df 

# run glm
glmm.interaction <- glmer(global_signal_amplitude ~ mental.state * alert.state + (1|subj_ID), 
                          data= gs.df, 
                          family = Gamma(link='inverse'),              
                          control = glmerControl(optimizer ='optimx', optCtrl=list(method='nlminb')))

# extract contrasts
emm <- emmeans(glmm.interaction, ~mental.state*alert.state, type='response')
custom <- list(
            
            'MINDBLANK - MINDWANDER' = rep(c(1,-1,0),4),
            'MINDBLANK - ONTASK' = rep(c(1,0,-1),4),
            'MINDWANDER - ONTASK' = rep(c(0,1,-1),4),

            'ExAlert - Alert' = c(rep(-1,3),rep(1,3),rep(0,6)),
            'ExAlert - Sleepy' = c(rep(0,3),rep(1,3),rep(0,3),rep(-1,3)),
            'ExAlert - ExSleepy' = c(rep(0,3),rep(1,3),rep(-1,3),rep(0,3)),
            'Alert - Sleepy' = c(rep(1,3),rep(0,3),rep(0,3),rep(-1,3)),
            'Alert - ExSleepy' = c(rep(1,3),rep(0,3),rep(-1,3),rep(0,3)),
            'Sleepy - ExSleepy' = c(rep(0,3),rep(0,3),rep(-1,3),rep(1,3)),

            'Alert : MINDBLANK-MINDWANDER' = c(1,-1, 0, rep(0,9)),
            'Alert : MINDBLANK-ONTASK' = c(1,0,-1,rep(0,9)),
            'Alert : MINDWANDER-ONTASK' = c(0,1,-1,rep(0,9)),

            'ExAlert : MINDBLANK-MINDWANDER' = c(rep(0,3),1,-1,0,rep(0,6)),
            'ExAlert : MINDBLANK-ONTASK' = c(rep(0,3),1,0,-1,rep(0,6)),
            'ExAlert : MINDWANDER-ONTASK' = c(rep(0,3),0,1,-1,rep(0,6)),

            'ExSleepy : MINDBLANK-MINDWANDER' = c(rep(0,6),1,-1,0,rep(0,3)),
            'ExSleepy : MINDBLANK-ONTASK' = c(rep(0,6),1,0,-1,rep(0,3)),
            'ExSleepy : MINDWANDER-ONTASK' = c(rep(0,6),0,1,-1,rep(0,3)),         

            'Sleepy : MINDBLANK-MINDWANDER' = c(rep(0,9),1,-1,0),
            'Sleepy : MINDBLANK-ONTASK' = c(rep(0,9),1,0,-1),
            'Sleepy : MINDWANDER-ONTASK' = c(rep(0,9),0,1,-1)
            )  

emm.cont <- contrast(emm,custom,adjust = 'fdr')
res <- summary(emm.cont, infer = c(TRUE, TRUE))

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