import sys


def read_nutascii(path):
    names, count = [], None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip().lower()
            if s.startswith("no. variables"):
                count = int(s.split(":")[1])
            if s.startswith("variables:"):
                rest = line.strip().split(":", 1)[1].split()
                if rest:
                    names.append(rest[1])
                while len(names) < count:
                    names.append(f.readline().split()[1])
            if s.startswith("values:"):
                break
        values = [token for line in f for token in line.split()]
    n = count + 1
    return names, [[float(x) for x in values[k + 1:k + n]] for k in range(0, len(values) - n + 1, n)]


if __name__ == "__main__":
    names, rows = read_nutascii(sys.argv[1])
    with open(sys.argv[2], "w") as out:
        out.write(",".join(["time_ns"] + names[1:]) + "\n")
        for r in rows:
            out.write(f"{r[0] * 1e9:.6f}," + ",".join(f"{x:.7g}" for x in r[1:]) + "\n")
