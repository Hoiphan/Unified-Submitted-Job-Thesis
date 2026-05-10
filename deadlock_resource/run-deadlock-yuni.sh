#!/bin/bash

echo "🚀 Bắt đầu kịch bản Deadlock Tranh chấp tài nguyên..."

# Xóa các job cũ nếu có
kubectl delete -f spark-deadlock-yuni.yaml --ignore-not-found &> /dev/null
kubectl delete -f flink-deadlock-yuni.yaml --ignore-not-found &> /dev/null
kubectl delete -f spark-deadlock.yaml --ignore-not-found &> /dev/null
kubectl delete -f flink-deadlock.yaml --ignore-not-found &> /dev/null
sleep 5

echo "⚡ Đang submit Spark và Flink CÙNG LÚC..."
# Chạy background bằng dấu '&' để submit đồng thời
kubectl apply -f spark-deadlock-yuni.yaml &
kubectl apply -f flink-deadlock-yuni.yaml &

# Đợi các lệnh background hoàn thành
wait

echo "✅ Đã submit xong! Hãy mở k9s hoặc dùng lệnh watch để xem tình trạng giằng co."
echo "Lệnh theo dõi: watch -n 1 kubectl get pods -o wide"