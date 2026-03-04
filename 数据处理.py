# ===================== 4.2 数据采集与整合 =====================
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

# 模拟生成游戏用户行为数据
def generate_game_data(n_users=1000, n_days=30):
    data = []
    for user_id in range(n_users):
        for day in range(n_days):
            date = datetime(2024, 1, 1) + timedelta(days=day)
            login_count = random.randint(0, 5)
            play_time = random.randint(0, 180) if login_count > 0 else 0
            level_cleared = random.randint(0, 10) if login_count > 0 else 0
            payment = random.randint(0, 100) if login_count > 0 else 0
            data.append([user_id, date, login_count, play_time, level_cleared, payment])
    df = pd.DataFrame(data, columns=['user_id', 'date', 'login_count', 'play_time', 'level_cleared', 'payment'])
    return df

# 模拟生成用户属性数据（补充缺失的文件）
def generate_user_profiles(n_users=1000):
    data = []
    for user_id in range(n_users):
        # 模拟年龄（18-60岁，含少量缺失值）
        age = random.randint(18, 60) if random.random() > 0.05 else np.nan
        # 模拟性别（男/女/未知，含少量缺失值）
        gender = random.choice(['male', 'female']) if random.random() > 0.03 else np.nan
        # 模拟用户等级
        level = random.randint(1, 50)
        data.append([user_id, age, gender, level])
    df = pd.DataFrame(data, columns=['user_id', 'age', 'gender', 'level'])
    return df

# 生成模拟数据
df = generate_game_data()
df.to_csv('game_user_data.csv', index=False)
print('游戏行为数据生成完成，数据形状：', df.shape)

# 生成用户属性数据（解决FileNotFoundError）
df_users = generate_user_profiles()
df_users.to_csv('user_profiles.csv', index=False)
print('用户属性数据生成完成，数据形状：', df_users.shape)

# 读取数据
df_logs = pd.read_csv('game_user_data.csv')
df_users = pd.read_csv('user_profiles.csv')

# 转换日期格式（解决可视化x轴问题）
df_logs['date'] = pd.to_datetime(df_logs['date'])

# 多源数据合并
df_merged = pd.merge(df_logs, df_users, on='user_id', how='left')
print('合并后数据形状：', df_merged.shape)
print(df_merged.head())


# ===================== 4.3 数据清洗与预处理 =====================
# 处理缺失值（使用合并后的数据集df_merged）
df_merged['age'] = df_merged['age'].fillna(df_merged['age'].median())
df_merged['gender'] = df_merged['gender'].fillna('unknown')

# 使用箱线图检测异常值
def detect_outliers(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    return outliers

# 检测并处理异常值（使用合并后的数据集）
outliers = detect_outliers(df_merged, 'play_time')
print(f'检测到{len(outliers)}个play_time异常值')

# 数据标准化（先备份原始数值，避免影响可视化）
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
# 关键修改：把level_cleared加入numeric_features
numeric_features = ['login_count', 'play_time', 'payment', 'level_cleared']
# 备份原始数值用于可视化（现在会包含level_cleared_raw）
df_merged[[f'{col}_raw' for col in numeric_features]] = df_merged[numeric_features]
# 对数值列标准化
df_merged[numeric_features] = scaler.fit_transform(df_merged[numeric_features])


# ===================== 4.4 探索性数据分析 =====================
import matplotlib.pyplot as plt
import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # Windows用SimHei，Linux/Mac用DejaVu Sans
plt.rcParams['axes.unicode_minus'] = False

# 绘制用户留存曲线
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 每日活跃用户趋势
daily_active = df_merged.groupby('date')['user_id'].nunique()
axes[0, 0].plot(daily_active.index, daily_active.values, color='#1f77b4')
axes[0, 0].set_title('每日活跃用户趋势', fontsize=12)
axes[0, 0].set_xlabel('日期')
axes[0, 0].set_ylabel('活跃用户数')
# 旋转x轴日期标签，避免重叠
axes[0, 0].tick_params(axis='x', rotation=45)

# 付费金额分布（使用原始未标准化的数据）
payment_raw = df_merged[df_merged['payment_raw'] > 0]['payment_raw']
axes[0, 1].hist(payment_raw, bins=30, color='#ff7f0e', alpha=0.7)
axes[0, 1].set_title('付费金额分布', fontsize=12)
axes[0, 1].set_xlabel('付费金额(元)')
axes[0, 1].set_ylabel('用户数量')

# 在线时长分布（使用原始未标准化的数据）
axes[1, 0].hist(df_merged['play_time_raw'], bins=30, color='#2ca02c', alpha=0.7)
axes[1, 0].set_title('在线时长分布', fontsize=12)
axes[1, 0].set_xlabel('在线时长(分钟)')
axes[1, 0].set_ylabel('用户数量')

# 登录频次与付费金额关系（使用原始数据）
axes[1, 1].scatter(df_merged['login_count_raw'], df_merged['payment_raw'], alpha=0.5, color='#d62728')
axes[1, 1].set_title('登录频次与付费金额关系', fontsize=12)
axes[1, 1].set_xlabel('登录频次')
axes[1, 1].set_ylabel('付费金额(元)')

plt.tight_layout()
plt.savefig('eda_analysis.png', dpi=300, bbox_inches='tight')  # bbox_inches避免标签被截断
plt.show()



# ===================== 5.1 基于K-Means聚类的用户分层运营策略 =====================
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# 准备聚类特征（使用标准化后的数据，现在包含level_cleared）
X = df_merged[numeric_features]

# 使用肘部法则+轮廓系数确定最优聚类数
inertias = []
silhouette_scores = []
K_range = range(2, 10)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X, kmeans.labels_))

# 绘制聚类分析图
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('聚类数K')
plt.ylabel('惯性')
plt.title('肘部法则')

plt.subplot(1, 2, 2)
plt.plot(K_range, silhouette_scores, 'ro-')
plt.xlabel('聚类数K')
plt.ylabel('轮廓系数')
plt.title('轮廓系数分析')

plt.tight_layout()
plt.savefig('cluster_analysis.png', dpi=300)
plt.show()

# 使用最优聚类数（4）进行聚类
optimal_k = 4
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df_merged['cluster'] = kmeans.fit_predict(X)

# 输出各簇统计特征（使用原始数值，结果更易理解）
print("===== 各用户群体特征统计 =====")
for i in range(optimal_k):
    cluster_data = df_merged[df_merged['cluster'] == i]
    print(f'群体{i+1}:')
    print(f'  用户数量: {len(cluster_data)}')
    print(f'  平均登录: {cluster_data["login_count_raw"].mean():.2f}')
    print(f'  平均时长: {cluster_data["play_time_raw"].mean():.2f}')
    print(f'  平均付费: {cluster_data["payment_raw"].mean():.2f}')
    print(f'  平均通关关卡: {cluster_data["level_cleared_raw"].mean():.2f}')  # 现在能正常访问
    print()

# ===================== 5.2 基于Apriori算法的道具关联推荐策略 =====================
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder

# 构建交易数据（用户购买的道具列表）
transactions = [
    ['红药水', '魔法书', '铁剑'],
    ['红药水', '蓝药水'],
    ['魔法书', '法杖'],
    ['红药水', '铁剑', '盾牌'],
    ['蓝药水', '法杖']
]

# 使用TransactionEncoder进行编码
te = TransactionEncoder()
te_ary = te.fit(transactions).transform(transactions)
df_items = pd.DataFrame(te_ary, columns=te.columns_)

# 使用Apriori算法挖掘频繁项集
frequent_itemsets = apriori(df_items, min_support=0.3, use_colnames=True)
frequent_itemsets = frequent_itemsets.sort_values('support', ascending=False)

print('频繁项集：')
print(frequent_itemsets)

# 生成关联规则
rules = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.5)
rules = rules.sort_values('lift', ascending=False)

print('\n关联规则（按提升度排序）：')
print(rules[['antecedents', 'consequents', 'support', 'confidence', 'lift']])

# 可视化关联规则
plt.figure(figsize=(10, 6))
plt.scatter(rules['support'], rules['confidence'], s=rules['lift']*100, alpha=0.6)
plt.xlabel('支持度')
plt.ylabel('置信度')
plt.title('关联规则散点图（气泡大小=提升度）')
plt.savefig('association_rules.png', dpi=300)
plt.show()

# ===================== 5.3 基于逻辑回归的用户流失预警与干预策略 =====================
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# 构建特征和标签
# 假设：7天内未登录的用户标记为流失（1），否则为留存（0）
df['churn'] = (df['login_count'] == 0).astype(int)

# 选择特征
feature_cols = ['play_time', 'level_cleared', 'payment']
X = df[feature_cols]
y = df['churn']

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 构建逻辑回归模型
lr_model = LogisticRegression(random_state=42)
lr_model.fit(X_train, y_train)

# 预测
y_pred = lr_model.predict(X_test)
y_pred_proba = lr_model.predict_proba(X_test)[:, 1]

# 评估模型
accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)

print(f'模型准确率: {accuracy:.4f}')
print(f'AUC值: {auc:.4f}')
print('\n分类报告：')
print(classification_report(y_test, y_pred))

# 输出特征重要性
feature_importance = pd.DataFrame({
    'feature': feature_cols,
    'coefficient': lr_model.coef_[0]
}).sort_values('coefficient', key=abs, ascending=False)

print('\n特征重要性：')
print(feature_importance)

# ===================== 5.4 基于实时流数据的运营监控策略 =====================
import time
from collections import deque


# 模拟实时在线人数监控
class OnlineMonitor:
    def __init__(self, window_size=60):
        self.online_users = set()
        self.login_history = deque(maxlen=window_size)

    def user_login(self, user_id):
        self.online_users.add(user_id)
        self.login_history.append(('login', user_id, time.time()))

    def user_logout(self, user_id):
        self.online_users.discard(user_id)
        self.login_history.append(('logout', user_id, time.time()))

    def get_online_count(self):
        return len(self.online_users)


# 使用示例
monitor = OnlineMonitor()
for i in range(100):
    monitor.user_login(f'user_{i}')
print(f'当前在线人数: {monitor.get_online_count()}')