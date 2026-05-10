# #!/bin/bash

# # Kiểm tra xem có truyền file YAML vào không
# if [ -z "$1" ]; then
#   echo "❌ Lỗi: Bạn chưa cung cấp file YAML để chạy!"
#   echo "👉 Hướng dẫn: ./measure-latency.sh <tên-file.yaml>"
#   echo "💡 Ví dụ: ./measure-latency.sh flink-latency-default.yaml"
#   exit 1
# fi

# YAML_FILE=$1

# echo "🧹 Đang dọn dẹp cụm (Xóa job Flink cũ nếu có)..."
# kubectl delete flinkdeployment flink-latency -n flink --ignore-not-found > /dev/null 2>&1
# sleep 10

# echo "🚀 Bắt đầu đo lường Startup Latency với cấu hình: $YAML_FILE"
# START_TIME=$(date +%s.%3N)

# # Submit Job bằng file được truyền vào
# kubectl apply -f "$YAML_FILE"

# # Vòng lặp chờ toàn bộ 21 pods (1 JM + 20 TM) sang trạng thái Running
# while true; do
#     RUNNING_PODS=$(kubectl get pods -n flink -l app=flink-latency --field-selector=status.phase=Running --no-headers 2>/dev/null | wc -l)
    
#     echo -ne "Đang khởi động... ($RUNNING_PODS/21 Pods Running)\r"
    
#     if [ "$RUNNING_PODS" -eq 21 ]; then
#         END_TIME=$(date +%s.%3N)
#         break
#     fi
#     sleep 0.5
# done

# echo ""
# echo "✅ Hoàn thành khởi động toàn bộ cụm Flink!"

# # Tính toán độ trễ (sử dụng công cụ bc để tính toán số thập phân)
# LATENCY=$(echo "$END_TIME - $START_TIME" | bc)
# echo "--------------------------------------------------------"
# echo "⏱️ TỔNG STARTUP LATENCY ($YAML_FILE): $LATENCY giây"
# echo "--------------------------------------------------------"

#!/bin/bash

DEFAULT_YAML="flink-latency-default.yaml"
YUNIKORN_YAML="flink-latency-yunikorn.yaml"

OUTPUT_CSV="latency-results.csv"

# Xóa file cũ nếu tồn tại
rm -f $OUTPUT_CSV

echo "scheduler,run,latency" >> $OUTPUT_CSV

measure_latency() {
    YAML_FILE=$1
    SCHEDULER_NAME=$2

    echo "=================================================="
    echo "🚀 Benchmark Scheduler: $SCHEDULER_NAME"
    echo "=================================================="

    for i in {1..10}
    do
        echo ""
        echo "🔄 Run $i/10"

        echo "🧹 Cleanup cluster..."
        kubectl delete flinkdeployment flink-latency -n flink --ignore-not-found > /dev/null 2>&1

        # Chờ pod terminate hoàn toàn
        sleep 15

        START_TIME=$(date +%s.%3N)

        kubectl apply -f "$YAML_FILE" > /dev/null 2>&1

        while true; do
            RUNNING_PODS=$(kubectl get pods -n flink \
              -l app=flink-latency \
              --field-selector=status.phase=Running \
              --no-headers 2>/dev/null | wc -l)

            echo -ne "⏳ Waiting Pods Running: $RUNNING_PODS/11\r"

            if [ "$RUNNING_PODS" -eq 11 ]; then
                END_TIME=$(date +%s.%3N)
                break
            fi

            sleep 0.5
        done

        LATENCY=$(echo "$END_TIME - $START_TIME" | bc)

        echo ""
        echo "✅ Latency Run $i: $LATENCY seconds"

        echo "$SCHEDULER_NAME,$i,$LATENCY" >> $OUTPUT_CSV
    done
}

# Chạy benchmark
measure_latency $DEFAULT_YAML "default-scheduler"
measure_latency $YUNIKORN_YAML "yunikorn-scheduler"

echo ""
echo "🎯 Benchmark completed!"
echo "📄 Result saved to: $OUTPUT_CSV"