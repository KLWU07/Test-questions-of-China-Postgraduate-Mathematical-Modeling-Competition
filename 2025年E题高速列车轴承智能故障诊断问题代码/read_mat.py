# read_mat_show.py
import sys
import scipy.io as sio

def show_mat_file(mat_path: str) -> None:
    """
    读取 .mat 文件并显示所有变量信息
    """
    try:
        mat_data = sio.loadmat(mat_path, struct_as_record=False, squeeze_me=True)
    except Exception as e:
        print("读取失败：", e)
        sys.exit(1)

    # 去掉 MATLAB 自动插入的元信息变量
    ignore_keys = {'__header__', '__version__', '__globals__'}
    var_keys = [k for k in mat_data if k not in ignore_keys]

    if not var_keys:
        print("文件里似乎没有用户变量。")
        return

    print(f'\nMAT 文件 "{mat_path}" 包含以下变量：\n')
    for k in var_keys:
        v = mat_data[k]
        print(f'变量名：{k}')
        print(f'  形状：{getattr(v, "shape", "N/A")}')
        print(f'  类型：{type(v).__name__}')
        print(f'  预览：{v}\n')

if __name__ == '__main__':
    if len(sys.argv) != 2:
        print("用法: python read_mat_show.py your_file.mat")
        sys.exit(1)
    show_mat_file(sys.argv[1])