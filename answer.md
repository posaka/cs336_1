# Problem (unicode1)

1. '\x00'
2. __repr__()是给python/编程者看的，print是显示出来的效果。
3. 交互式python环境中下一行打印的是repr，所以chr(0)直接显示就是'\x00'。如果print的话，那chr(0)显示的就是啥也没有，不是空格。

# Problem (unicode2)

1. utf8对英文和符号更省空间。网络上主流语料都是utf8
2. 有字符不是单个字节的就炸了。比如中文。

3. 看二进制。11000011 00101000是非法的，因为第二个应该是10开头才是正确的接下去

# 2.7 Experiments

1. TinyStories 是 4.06， owt 是 4.49
2. Encoding owt_sample with TinyStories' tokenizer reduces the compression ratio to 3.35.
3. 4405 byte/second 187265795.60696414s
4. 
