cd ~/python/task1
ls
unzip hate1-train.zip -d train
ls train


cd ~/python/task2 (goes also for 1)
unzip hate2-train.zip -d train
python hate2.py cv train

when test dqtq comes out : 
cd ~/python/taskX
unzip -q hateX-test.zip -d test
ls test/data/hateX/test | head -3
python hateX.py predict train test predictions.txt

