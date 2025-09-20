import paramiko

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

client.connect("192.168.137.186", 22, "xilinx", "xilinx")
stdin,stdout,stderror = client.exec_command('scp save_read_test_torch.pt '
                    'xilinx@192.168.137.186:/home/xilinx/save_read_test_torch.pt')
print(stdout.read().decode("UTF-8"))
