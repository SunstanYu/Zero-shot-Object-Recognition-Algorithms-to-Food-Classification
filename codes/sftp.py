import paramiko

transport = paramiko.Transport(('192.168.137.186', 22))
transport.connect(username='xilinx', password='xilinx')

sftp = paramiko.SFTPClient.from_transport(transport)  # 如果连接需要密钥，则要加上一个参数，hostkey="密钥"

# sftp.put('save_read_test_torch.pt', '/home/xilinx/jupyter_notebooks/Project/codes/save_read_test_torch.pt')
# sftp.put('read_test_feature.npy', '/home/xilinx/jupyter_notebooks/Project/codes/read_test_feature.npy')

sftp.put('save_read_test_torch.pt', '/home/xilinx/save_read_test_torch.pt')
sftp.put('read_test_feature.npy', '/home/xilinx/read_test_feature.npy')

transport.close()  # 关闭连接