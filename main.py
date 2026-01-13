import warnings
import argparse
import logging
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
from pathlib import Path





logging.basicConfig(level=logging.WARN)
logger=logging.getLogger(__name__)
#get arguments from command
parser=argparse.ArgumentParser()
parser.add_argument("--alpha",type=float,required=False,default=0.7)
parser.add_argument("--l1_ratio",type=float,required=False,default=0.7)
args=parser.parse_args()

#evaluation function
def eval_metrics(actual,pred):
    rmse=np.sqrt(mean_squared_error(actual,pred))
    mae=mean_absolute_error(actual,pred)
    r2=r2_score(actual,pred)
    return rmse, mae, r2

if __name__=="__main__":
    warnings.filterwarnings("ignore")
    np.random.seed(40)

    # read rhe wine-quality sv
    data=pd.read_csv("red-wine-quality.csv")
    data.to_csv("data/red-wine-quality.csv",index=False)
    # Split the data into training and testing sets
    train,test=train_test_split(data,test_size=0.25,random_state=42)
    # predicted column is quality
    train_x=train.drop(["quality"],axis=1)
    test_x=test.drop(["quality"],axis=1)
    train_y=train[["quality"]]
    test_y=test[["quality"]]

    alpha=args.alpha
    l1_ratio=args.l1_ratio



    mlflow.set_tracking_uri(uri="")#set
    #mlflow.set_tracking_uri(uri="./mytracks")
    print(f"The set tracking uri is {mlflow.get_tracking_uri()}")
    exp_id=mlflow.create_experiment(name="exp_create_exp_artifact",
                                    tags={"version":"v1","priority":"p1"},
                                    artifact_location=Path.cwd().joinpath("myartifacts").as_uri())#new artifact location
    get_exp=mlflow.get_experiment(exp_id)

    print(f"Name:{get_exp.name}")
    print(f"Experiment_id: {get_exp.experiment_id}")
    print(f"Artifact Location: {get_exp.artifact_location}")
    print(f"Tags: {get_exp.tags}")
    print(f"Lifecycle_stage: {get_exp.lifecycle_stage}")
    print(f"Creation timestamp: {get_exp.creation_time}")

    with mlflow.start_run(experiment_id=exp_id):
        lr=ElasticNet(alpha=alpha,l1_ratio=l1_ratio,random_state=42)
        lr.fit(train_x,train_y)
        predicted_qualities=lr.predict(test_x)
        (rmse,mae,r2)=eval_metrics(test_y,predicted_qualities)
        print(f"Elasticnet model (alpha={alpha},l1_ratio={l1_ratio})")
        print(f"RMSE={rmse}")
        print(f"MAE={mae}")
        print(f"R2={r2}")
        # log metrics
        mlflow.log_param("alpha",alpha)
        mlflow.log_param("l1_ratio",l1_ratio)
        mlflow.log_metric("rmse",rmse)
        mlflow.log_metric("mae",mae)
        mlflow.log_metric("r2",r2)
        mlflow.sklearn.log_model(lr,"mymodel")



