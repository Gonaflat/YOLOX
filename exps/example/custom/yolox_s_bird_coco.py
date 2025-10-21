#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.
import os

from yolox.exp import Exp as MyExp

# Стандартные 80 классов COCO для заполнения списка
COCO_CLASSES = (
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
  "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
  "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
  "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
  "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
  "hair drier", "toothbrush",
)


class Exp(MyExp):
    def __init__(self):
        super(Exp, self).__init__()

        # --- Основные настройки модели ---
        self.depth = 0.33
        self.width = 0.50
        # Важно: дайте ему новое имя, чтобы папка с весами не смешалась со старой
        self.exp_name = "yolox_s_bird_coco" 

        # --- Настройки датасета ---
        # Убедитесь, что этот путь правильный!
        self.data_dir = "datasets/pigeons_yolox_25_09"
        
        # ИЗМЕНЕНИЕ №1 и №2: Указываем на новые файлы, созданные скриптом
        self.train_ann = "instances_train2017.json"
        self.val_ann = "instances_val2017.json"

        # --- Настройки классов ---
        self.num_classes = 80 # ОСТАВЛЯЕМ 80

        # ИЗМЕНЕНИЕ №3: 
        # Больше не нужно ничего подменять. 
        # Просто используем стандартный список COCO, где "bird" имеет ID 14.
        self.cls_names = COCO_CLASSES 

        # --- Настройки обучения ---
        self.max_epoch = 10 # 100 эпох должно быть достаточно для дообучения
        self.data_num_workers = 4
        self.eval_interval = 1 # Можно поставить 10, чтобы проверять каждые 10 эпох