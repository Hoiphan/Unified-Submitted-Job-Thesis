import pandas as pd
import matplotlib.pyplot as plt

# Đọc dữ liệu
df = pd.read_csv("latency-results.csv")

# ==============================
# LINE CHART THEO 10 LẦN CHẠY
# ==============================

plt.figure(figsize=(10,6))

# Lấy dữ liệu từng scheduler
default_df = df[df["scheduler"] == "default-scheduler"]
yunikorn_df = df[df["scheduler"] == "yunikorn-scheduler"]

# Vẽ line chart
plt.plot(
    default_df["run"],
    default_df["latency"],
    marker='o',
    label='Default Scheduler'
)

plt.plot(
    yunikorn_df["run"],
    yunikorn_df["latency"],
    marker='o',
    label='YuniKorn Scheduler'
)

# Label
plt.xlabel("Run")
plt.ylabel("Startup Latency (seconds)")
plt.title("Flink Startup Latency Across 10 Runs")

# Hiển thị số run
plt.xticks(range(1,11))

# Grid
plt.grid(True)

# Legend
plt.legend()

# Lưu biểu đồ
plt.tight_layout()
plt.savefig("latency-line-chart.png")

# Hiển thị
plt.show()


# ==============================
# BAR CHART TRUNG BÌNH
# ==============================

avg = df.groupby("scheduler")["latency"].mean()

plt.figure(figsize=(8,5))

avg.plot(kind='bar')

plt.ylabel("Average Startup Latency (seconds)")
plt.xlabel("Scheduler")
plt.title("Average Flink Startup Latency")

plt.xticks(rotation=0)

# Hiển thị giá trị trên cột
for i, value in enumerate(avg):
    plt.text(i, value + 0.1, f"{value:.2f}s", ha='center')

plt.tight_layout()
plt.savefig("latency-average-bar.png")

plt.show()