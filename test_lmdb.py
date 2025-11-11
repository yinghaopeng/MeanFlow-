import lmdb


def inspect_lmdb_keys(lmdb_path, num_samples=10):
    """
    检查LMDB数据库中的键名

    参数:
        lmdb_path: LMDB数据库的路径
        num_samples: 要检查的样本数量（默认前10个）
    """
    try:
        # 以只读方式打开LMDB环境[1,2,5](@ref)
        env = lmdb.open(lmdb_path, map_size=1099511627776, readonly=True, lock=False, readahead=False)# 1099511627776

        # 开始事务[3,6](@ref)
        with env.begin() as txn:
            # 使用游标遍历数据库[1,4](@ref)
            cursor = txn.cursor()
            key_count = 0

            print(f"检查LMDB数据库: {lmdb_path}")
            print("=" * 50)

            for key, value in cursor:
                key_count += 1
                print(f"键 {key_count}: {key}")

                # 只显示前num_samples个样本以避免输出过长
                if key_count >= num_samples:
                    print(f"\n已显示前{num_samples}个键，停止检查...")
                    break

            print("=" * 50)
            print(f"数据库总共包含 approximately {cursor.count()} 个键值对")

    except Exception as e:
        print(f"检查数据库时出错: {e}")
    finally:
        if 'env' in locals():
            env.close()


if __name__ == "__main__":
    # 指定你的LMDB数据库路径
    lmdb_path = "/home/sdbdata/Pengyinghao/MF_torch/tinyImageNet/tiny-imagenet-200/train_lmdb"

    # 检查前20个键（你可以调整这个数量）
    inspect_lmdb_keys(lmdb_path, num_samples=20)