---
name: file_server
title: 启动文件服务
usage: '{"directory": "/要共享的目录", "port": 8000}'
---

## brief
启动本地文件服务。输入一个文件目录后，将该目录通过 HTTP 提供访问。

## details
用途：把用户指定的本地目录启动为局域网 HTTP 文件服务。

需要的信息：
- `serverfile`: /Users/liuchong/workspace/bin/file_server.py 文件服务脚本。
- `directory`：要共享的本地文件目录，必须由用户提供。
- `port`：可选，默认使用 `8000`。

动作说明：
1. 如果用户没有提供目录，先询问要共享哪个目录。
2. 如果用户提供了目录，将目录和端口文件服务脚本，并调用 `shell_exec` 工具后台启动文件服务。
```
  "cmd": ["python3", "{serverfile}", "-d", "{directory}", "-p", "{port}"],
  "background": true
```
3. Action 执行成功后，把返回的访问地址和 PID 告诉用户。
