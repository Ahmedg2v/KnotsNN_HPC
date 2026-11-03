import numpy as np
from NN_modules.batches import batch_gen_2, batch_gen_3
from NN_modules.preprocessing import tanh_norm
from NN_modules.losses import Cross_Entropy_Loss
from NN_modules.misc import save_model
from NN_modules.layers import Dense

def Train_2(type_1, type_2, lookup_table, model, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate', filename=None):
    arr_1 = lookup_table[type_1]
    arr_2 = lookup_table[type_2]
    base_seed = 123456 + task_id*1000

    errors=[]
    accuracy=[]
    for k in range(epochs):
        seed = base_seed + k
        rng = np.random.default_rng(seed)
        
        batch=batch_gen_2(arr_1,arr_2 ,batch_size,target_size,rng,mode)
        output=tanh_norm(batch[0])
        real=batch[1]
    
        for layer in model:
            output = layer.forward(output)
    
        accuracy.append(np.sum(np.argmax(output, axis=1) ==  np.argmax(real, axis=1)) / len(np.argmax(output, axis=1)))
        errors.append(Cross_Entropy_Loss.forward(output,real))
        grad=Cross_Entropy_Loss.backward(output,real)
    
        for layer in reversed(model[:-1]):
            grad = layer.backward(grad)
        
        optimizer.t+=1
        for layer in model:
            optimizer.update(layer)
    
    errors=np.array(errors)
    accuracy=np.array(accuracy)
    
    if filename is not None:
        save_model(model, filename, errors=errors, accuracy=accuracy)

    else:
        hidden_ = [str(layer.input_size) for layer in model if isinstance(layer, Dense)]
        hidden_layers = "_"+"_".join(hidden_)
        save_model(model, f'model_parameters_{hidden_layers}_{type_1},{type_2}_{mode}_{batch_size}bsize_{optimizer}{optimizer.learning_rate}_{epochs}epochs.npz', errors=errors, accuracy=accuracy)


def Train_3(type_1, type_2, type_3, lookup_table, model, task_id, batch_size, epochs, optimizer, target_size=2200, mode='xyz_rotate', filename=None):
    arr_1 = lookup_table[type_1]
    arr_2 = lookup_table[type_2]
    arr_3 = lookup_table[type_3]
    base_seed = 123456 + task_id*1000

    errors=[]
    accuracy=[]
    for k in range(epochs):
        seed = base_seed + k
        rng = np.random.default_rng(seed)
        
        batch=batch_gen_3(arr_1,arr_2,arr_3,batch_size,target_size,rng,mode)
        output=tanh_norm(batch[0])
        real=batch[1]
    
        for layer in model:
            output = layer.forward(output)
    
        accuracy.append(np.sum(np.argmax(output, axis=1) ==  np.argmax(real, axis=1)) / len(np.argmax(output, axis=1)))
        errors.append(Cross_Entropy_Loss.forward(output,real))
        grad=Cross_Entropy_Loss.backward(output,real)
    
        for layer in reversed(model[:-1]):
            grad = layer.backward(grad)
        
        optimizer.t+=1
        for layer in model:
            optimizer.update(layer)
    
    errors=np.array(errors)
    accuracy=np.array(accuracy)
    
    if filename is not None:
        save_model(model, filename, errors=errors, accuracy=accuracy)

    else:
        hidden_ = [str(layer.input_size) for layer in model if isinstance(layer, Dense)]
        hidden_layers = "_"+"_".join(hidden_)
        save_model(model, f'model_parameters_{hidden_layers}_{type_1},{type_2},{type_3}_{mode}_{batch_size}bsize_{optimizer}{optimizer.learning_rate}_{epochs}epochs.npz', errors=errors, accuracy=accuracy)



def Test_2(type_1, type_2, lookup_table, model, task_id, batch_size, epochs, target_size=2200, mode='xyz_rotate'):
    arr_1 = lookup_table[type_1]
    arr_2 = lookup_table[type_2]
    base_seed = 123456 + task_id*1000

    errors=[]
    accuracy=[]
    for k in range(epochs):
        seed = base_seed + k
        rng = np.random.default_rng(seed)
        
        batch=batch_gen_2(arr_1,arr_2 ,batch_size,target_size,rng,mode)
        output=tanh_norm(batch[0])
        real=batch[1]
    
        for layer in model:
            output = layer.forward(output)
    
        accuracy.append(np.sum(np.argmax(output, axis=1) ==  np.argmax(real, axis=1)) / len(np.argmax(output, axis=1)))
        errors.append(Cross_Entropy_Loss.forward(output,real))
    
    errors=np.array(errors)
    accuracy=np.array(accuracy)
    print(f'Task {task_id}: {type_1},{type_2} - Test Accuracy: {np.mean(accuracy)}, Test Loss: {np.mean(errors)}')
    return errors, accuracy

def Test_3(type_1, type_2, type_3, lookup_table, model, task_id, batch_size, epochs, target_size=2200, mode='xyz_rotate'):
    arr_1 = lookup_table[type_1]
    arr_2 = lookup_table[type_2]
    arr_3 = lookup_table[type_3]
    base_seed = 123456 + task_id*1000

    errors=[]
    accuracy=[]
    for k in range(epochs):
        seed = base_seed + k
        rng = np.random.default_rng(seed)
        
        batch=batch_gen_3(arr_1,arr_2,arr_3,batch_size,target_size,rng,mode)
        output=tanh_norm(batch[0])
        real=batch[1]
    
        for layer in model:
            output = layer.forward(output)
    
        accuracy.append(np.sum(np.argmax(output, axis=1) ==  np.argmax(real, axis=1)) / len(np.argmax(output, axis=1)))
        errors.append(Cross_Entropy_Loss.forward(output,real))
    
    errors=np.array(errors)
    accuracy=np.array(accuracy)
    print(f'Task {task_id}: {type_1},{type_2},{type_3} - Test Accuracy: {np.mean(accuracy)}, Test Loss: {np.mean(errors)}')
    return errors, accuracy
