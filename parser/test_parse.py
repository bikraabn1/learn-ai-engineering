import argparse

parser = argparse.ArgumentParser()

parser.add_argument('-n', '--name', required = True, help = "Masukkan Nama Anda")
args = parser.parse_args()

print(f"Halo {args.name}, Selamat Datang di Dunia Pemrograman Python!")