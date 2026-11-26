#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#ifndef NATIVEAI_VULKAN_SHADER_PATH
#define NATIVEAI_VULKAN_SHADER_PATH "gemm.comp.spv"
#endif
namespace nai::gpu {
namespace {
struct Buffer { VkBuffer buffer=VK_NULL_HANDLE; VkDeviceMemory memory=VK_NULL_HANDLE; VkDeviceSize size=0; };
struct Context {
 VkInstance instance=VK_NULL_HANDLE; VkPhysicalDevice physical=VK_NULL_HANDLE; VkDevice device=VK_NULL_HANDLE;
 VkQueue queue=VK_NULL_HANDLE; std::uint32_t family=0; VkPhysicalDeviceMemoryProperties memory{};
 VkDescriptorSetLayout set_layout=VK_NULL_HANDLE; VkPipelineLayout pipeline_layout=VK_NULL_HANDLE; VkPipeline pipeline=VK_NULL_HANDLE;
 VkDescriptorPool descriptor_pool=VK_NULL_HANDLE; VkCommandPool command_pool=VK_NULL_HANDLE; VkCommandBuffer command=VK_NULL_HANDLE; VkFence fence=VK_NULL_HANDLE;
 std::string name; std::mutex mutex; bool ready=false; std::string failure; VkDeviceSize max_storage_range=0; std::uint32_t max_group_x=0,max_group_y=0;
 ~Context(){ if(device){vkDeviceWaitIdle(device);if(fence)vkDestroyFence(device,fence,nullptr);if(command_pool)vkDestroyCommandPool(device,command_pool,nullptr);if(descriptor_pool)vkDestroyDescriptorPool(device,descriptor_pool,nullptr);if(pipeline)vkDestroyPipeline(device,pipeline,nullptr);if(pipeline_layout)vkDestroyPipelineLayout(device,pipeline_layout,nullptr);if(set_layout)vkDestroyDescriptorSetLayout(device,set_layout,nullptr);vkDestroyDevice(device,nullptr);}if(instance)vkDestroyInstance(instance,nullptr); }
 bool init(){
  VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};app.pApplicationName="NativeAI";app.applicationVersion=VK_MAKE_VERSION(3,2,0);app.pEngineName="NativeAI Compute";app.apiVersion=VK_API_VERSION_1_1;
  VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};ici.pApplicationInfo=&app;VkResult r=vkCreateInstance(&ici,nullptr,&instance);if(r!=VK_SUCCESS){failure="vkCreateInstance failed: "+std::to_string(r);return false;}
  std::uint32_t count=0;vkEnumeratePhysicalDevices(instance,&count,nullptr);if(!count){failure="no Vulkan physical device found";return false;}std::vector<VkPhysicalDevice> devices(count);vkEnumeratePhysicalDevices(instance,&count,devices.data());
  for(auto p:devices){std::uint32_t qn=0;vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,nullptr);std::vector<VkQueueFamilyProperties> qs(qn);vkGetPhysicalDeviceQueueFamilyProperties(p,&qn,qs.data());for(std::uint32_t i=0;i<qn;++i)if(qs[i].queueFlags&VK_QUEUE_COMPUTE_BIT){physical=p;family=i;break;}if(physical)break;}
  if(!physical){failure="no Vulkan compute queue found";return false;}VkPhysicalDeviceProperties props{};vkGetPhysicalDeviceProperties(physical,&props);name=props.deviceName;max_storage_range=props.limits.maxStorageBufferRange;max_group_x=props.limits.maxComputeWorkGroupCount[0];max_group_y=props.limits.maxComputeWorkGroupCount[1];vkGetPhysicalDeviceMemoryProperties(physical,&memory);
  float priority=1.0f;VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};qci.queueFamilyIndex=family;qci.queueCount=1;qci.pQueuePriorities=&priority;VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};dci.queueCreateInfoCount=1;dci.pQueueCreateInfos=&qci;r=vkCreateDevice(physical,&dci,nullptr,&device);if(r!=VK_SUCCESS){failure="vkCreateDevice failed: "+std::to_string(r);return false;}vkGetDeviceQueue(device,family,0,&queue);
  std::ifstream f(NATIVEAI_VULKAN_SHADER_PATH,std::ios::binary|std::ios::ate);if(!f){failure="cannot open Vulkan compute shader: " NATIVEAI_VULKAN_SHADER_PATH;return false;}auto bytes=f.tellg();if(bytes<=0||bytes%4){failure="invalid SPIR-V shader size";return false;}std::vector<std::uint32_t> code(static_cast<std::size_t>(bytes)/4);f.seekg(0);f.read(reinterpret_cast<char*>(code.data()),bytes);if(!f){failure="failed reading SPIR-V shader";return false;}
  VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};smi.codeSize=static_cast<std::size_t>(bytes);smi.pCode=code.data();VkShaderModule module=VK_NULL_HANDLE;r=vkCreateShaderModule(device,&smi,nullptr,&module);if(r!=VK_SUCCESS){failure="vkCreateShaderModule failed: "+std::to_string(r);return false;}
  VkDescriptorSetLayoutBinding bindings[3]{};for(std::uint32_t i=0;i<3;++i){bindings[i].binding=i;bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;bindings[i].descriptorCount=1;bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;}VkDescriptorSetLayoutCreateInfo sl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};sl.bindingCount=3;sl.pBindings=bindings;r=vkCreateDescriptorSetLayout(device,&sl,nullptr,&set_layout);if(r!=VK_SUCCESS){vkDestroyShaderModule(device,module,nullptr);failure="descriptor layout creation failed";return false;}
  VkPushConstantRange range{};range.stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;range.offset=0;range.size=3*sizeof(std::uint32_t);VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};pli.setLayoutCount=1;pli.pSetLayouts=&set_layout;pli.pushConstantRangeCount=1;pli.pPushConstantRanges=&range;r=vkCreatePipelineLayout(device,&pli,nullptr,&pipeline_layout);if(r!=VK_SUCCESS){vkDestroyShaderModule(device,module,nullptr);failure="pipeline layout creation failed";return false;}
  VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};stage.stage=VK_SHADER_STAGE_COMPUTE_BIT;stage.module=module;stage.pName="main";VkComputePipelineCreateInfo pci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};pci.stage=stage;pci.layout=pipeline_layout;r=vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pci,nullptr,&pipeline);vkDestroyShaderModule(device,module,nullptr);if(r!=VK_SUCCESS){failure="compute pipeline creation failed: "+std::to_string(r);return false;}
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};VkDescriptorPoolCreateInfo dp{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};dp.flags=VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;dp.maxSets=1;dp.poolSizeCount=1;dp.pPoolSizes=&ps;r=vkCreateDescriptorPool(device,&dp,nullptr,&descriptor_pool);if(r!=VK_SUCCESS){failure="descriptor pool creation failed";return false;}
  VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};cp.queueFamilyIndex=family;cp.flags=VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;r=vkCreateCommandPool(device,&cp,nullptr,&command_pool);if(r!=VK_SUCCESS){failure="command pool creation failed";return false;}VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};ca.commandPool=command_pool;ca.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY;ca.commandBufferCount=1;r=vkAllocateCommandBuffers(device,&ca,&command);if(r!=VK_SUCCESS){failure="command buffer allocation failed";return false;}VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};r=vkCreateFence(device,&fi,nullptr,&fence);if(r!=VK_SUCCESS){failure="fence creation failed";return false;}ready=true;return true;
 }
 std::uint32_t memory_type(std::uint32_t bits){for(std::uint32_t i=0;i<memory.memoryTypeCount;++i)if((bits&(1u<<i))&&(memory.memoryTypes[i].propertyFlags&(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))==(VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))return i;return UINT32_MAX;}
 bool make_buffer(VkDeviceSize size,Buffer& b){b.size=size;VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};bi.size=size;bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;if(vkCreateBuffer(device,&bi,nullptr,&b.buffer)!=VK_SUCCESS)return false;VkMemoryRequirements req{};vkGetBufferMemoryRequirements(device,b.buffer,&req);auto type=memory_type(req.memoryTypeBits);if(type==UINT32_MAX)return false;VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};ai.allocationSize=req.size;ai.memoryTypeIndex=type;if(vkAllocateMemory(device,&ai,nullptr,&b.memory)!=VK_SUCCESS)return false;if(vkBindBufferMemory(device,b.buffer,b.memory,0)!=VK_SUCCESS)return false;return true;}
 void destroy_buffer(Buffer& b){if(b.buffer)vkDestroyBuffer(device,b.buffer,nullptr);if(b.memory)vkFreeMemory(device,b.memory,nullptr);b={};}
 bool write(Buffer& b,const void* data,VkDeviceSize size){void* p=nullptr;if(vkMapMemory(device,b.memory,0,size,0,&p)!=VK_SUCCESS)return false;std::memcpy(p,data,static_cast<std::size_t>(size));vkUnmapMemory(device,b.memory);return true;}
 bool read(Buffer& b,void* data,VkDeviceSize size){void* p=nullptr;if(vkMapMemory(device,b.memory,0,size,0,&p)!=VK_SUCCESS)return false;std::memcpy(data,p,static_cast<std::size_t>(size));vkUnmapMemory(device,b.memory);return true;}
};
Context& context(){static Context c;static std::once_flag once;std::call_once(once,[&](){c.init();});return c;}
}
bool vulkan_available(std::string& info){auto& c=context();if(!c.ready){info=c.failure;return false;}info=c.name;return true;}
bool vulkan_gemm_f32(const float* a,const float* b,float* out,std::size_t m,std::size_t n,std::size_t k,std::string& error){
 if(!a||!b||!out||!m||!n||!k||m>UINT32_MAX||n>UINT32_MAX||k>UINT32_MAX||m>SIZE_MAX/k||k>SIZE_MAX/n||m>SIZE_MAX/n||m*k>UINT32_MAX||k*n>UINT32_MAX||m*n>UINT32_MAX||m*n>SIZE_MAX/sizeof(float)){error="Vulkan GEMM received invalid buffers or dimensions.";return false;}
 auto& c=context();if(!c.ready){error=c.failure;return false;}std::lock_guard<std::mutex> lock(c.mutex);
 const VkDeviceSize as=m*k*sizeof(float),bs=k*n*sizeof(float),cs=m*n*sizeof(float);Buffer ab,bb,cb;auto cleanup=[&](){c.destroy_buffer(ab);c.destroy_buffer(bb);c.destroy_buffer(cb);};
 if(as>c.max_storage_range||bs>c.max_storage_range||cs>c.max_storage_range||(n+15)/16>c.max_group_x||(m+15)/16>c.max_group_y){error="Vulkan GEMM dimensions exceed this GPU's storage-buffer or dispatch limits.";return false;}
 if(!c.make_buffer(as,ab)||!c.make_buffer(bs,bb)||!c.make_buffer(cs,cb)){cleanup();error="Vulkan could not allocate host-visible storage buffers.";return false;}
 if(!c.write(ab,a,as)||!c.write(bb,b,bs)){cleanup();error="Vulkan failed uploading GEMM inputs.";return false;}
 VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};ai.descriptorPool=c.descriptor_pool;ai.descriptorSetCount=1;ai.pSetLayouts=&c.set_layout;VkDescriptorSet set=VK_NULL_HANDLE;VkResult r=vkAllocateDescriptorSets(c.device,&ai,&set);if(r!=VK_SUCCESS){cleanup();error="Vulkan descriptor allocation failed.";return false;}
 VkDescriptorBufferInfo infos[3]{{ab.buffer,0,as},{bb.buffer,0,bs},{cb.buffer,0,cs}};VkWriteDescriptorSet writes[3]{};for(std::uint32_t i=0;i<3;++i){writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;writes[i].dstSet=set;writes[i].dstBinding=i;writes[i].descriptorCount=1;writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;writes[i].pBufferInfo=&infos[i];}vkUpdateDescriptorSets(c.device,3,writes,0,nullptr);
 vkResetFences(c.device,1,&c.fence);vkResetCommandBuffer(c.command,0);VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};begin.flags=VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;r=vkBeginCommandBuffer(c.command,&begin);if(r!=VK_SUCCESS){vkFreeDescriptorSets(c.device,c.descriptor_pool,1,&set);cleanup();error="Vulkan command recording could not begin.";return false;}
 vkCmdBindPipeline(c.command,VK_PIPELINE_BIND_POINT_COMPUTE,c.pipeline);vkCmdBindDescriptorSets(c.command,VK_PIPELINE_BIND_POINT_COMPUTE,c.pipeline_layout,0,1,&set,0,nullptr);std::uint32_t dims[3]{static_cast<std::uint32_t>(m),static_cast<std::uint32_t>(n),static_cast<std::uint32_t>(k)};vkCmdPushConstants(c.command,c.pipeline_layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(dims),dims);vkCmdDispatch(c.command,static_cast<std::uint32_t>((n+15)/16),static_cast<std::uint32_t>((m+15)/16),1);r=vkEndCommandBuffer(c.command);
 if(r==VK_SUCCESS){VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};submit.commandBufferCount=1;submit.pCommandBuffers=&c.command;r=vkQueueSubmit(c.queue,1,&submit,c.fence);}if(r==VK_SUCCESS)r=vkWaitForFences(c.device,1,&c.fence,VK_TRUE,UINT64_MAX);
 bool ok=r==VK_SUCCESS&&c.read(cb,out,cs);vkFreeDescriptorSets(c.device,c.descriptor_pool,1,&set);cleanup();if(!ok){error="Vulkan GEMM execution/readback failed: "+std::to_string(r);return false;}return true;
}
}
